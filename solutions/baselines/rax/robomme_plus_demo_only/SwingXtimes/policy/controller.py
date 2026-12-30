"""SwingXtimes controller: pick colored cube, swing between right/left targets X times,
place on the final target, press the button.  Observation-driven (front + wrist RGB,
pixel_to_position for 3-D), with defensive parsing of the (unseen) MCP formats."""
import json
import math
import os
import re
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from mcpio import (find_keys, OrientLocator, tilt_correction, Reply, PoseLocator, WristCamPoseLocator, FingerLocator, parse_points, project_front,
                   front_ray_plane, backproject_depth, find_matrices, numeric_list, flatten,
                   HOME_TCP, FRONT_K, FRONT_E, WRIST_K, ROBOT_BASE)
from tracking import TargetTracker, flat_white_candidates
from perception import color_mask, white_mask, label, square_angle, sample_pixels, detect_scene, COLORS

POS_SCALE = 0.05
ROT_SCALE = 0.5
OUT_DIR = "/workspace/output"
T0 = time.time()
WALL_LIMIT = 4000.0

HOVER_Z = 0.15
SWING_Z = 0.085     # tcp height while visiting targets (expert: 0.074-0.10)
SWING_V = 0.015     # m per step while carrying the cube
SEARCH_R = 0.04    # search circle radius when no visit flash is seen
TRAVEL_Z = 0.17     # high travel after the swings, so no target is visited again
GRASP_Z = 0.02
PLACE_Z = 0.045     # release height (expert opened at 0.05)
PRESS_Z = 0.007
RED_THR = 0.25


class EpisodeEnded(Exception):
    pass


# ============================================================ logging
class Logger:
    def __init__(self):
        self.f = None
        try:
            os.makedirs(OUT_DIR, exist_ok=True)
            self.f = open(os.path.join(OUT_DIR, "controller_log.txt"), "a")
        except Exception:
            self.f = None

    def __call__(self, msg):
        line = "[%7.1fs] %s" % (time.time() - T0, msg)
        try:
            print(line, flush=True)
        except Exception:
            pass
        if self.f:
            try:
                self.f.write(line + "\n"); self.f.flush()
            except Exception:
                pass

    def dump(self, name, obj):
        try:
            with open(os.path.join(OUT_DIR, name), "w") as fh:
                json.dump(obj, fh, indent=1, default=str)
        except Exception:
            pass

    def image(self, name, arr):
        try:
            from PIL import Image
            Image.fromarray(np.asarray(arr).astype(np.uint8)).save(os.path.join(OUT_DIR, name))
        except Exception:
            pass


def shrink(obj, depth=0):
    """Small JSON summary of a reply (long lists truncated)."""
    if depth > 6:
        return "..."
    if isinstance(obj, dict):
        return {k: shrink(v, depth + 1) for k, v in list(obj.items())[:60]}
    if isinstance(obj, list):
        if len(obj) > 24:
            return [shrink(v, depth + 1) for v in obj[:8]] + ["... len=%d" % len(obj)]
        return [shrink(v, depth + 1) for v in obj]
    if isinstance(obj, str) and len(obj) > 400:
        return obj[:400] + "..."
    return obj


# ============================================================ observation wrapper
class Obs:
    def __init__(self, reply):
        self.reply = reply
        self.meta = reply.meta
        self.front = None
        self.wrist = None
        self.front_depth = None
        self.wrist_depth = None
        self.step_id = reply.step_id()
        self.pos = None
        self.fingers = None
        self.R = None


def _refs():
    try:
        z = np.load(os.path.join(HERE, "refs.npz"))
        return z["front"], z["wrist"]
    except Exception:
        return None, None


def _small(a):
    a = np.asarray(a, float)
    if a.shape[:2] != (256, 256):
        try:
            ys = np.linspace(0, a.shape[0] - 1, 256).astype(int)
            xs = np.linspace(0, a.shape[1] - 1, 256).astype(int)
            a = a[ys][:, xs]
        except Exception:
            return None
    return a[..., :3].reshape(32, 8, 32, 8, 3).mean((1, 3))


class Robot:
    def __init__(self, ctx, log):
        self.ctx = ctx
        self.log = log
        self.pose_loc = PoseLocator(log)
        self.cam_loc = WristCamPoseLocator(log)
        self.fing_loc = FingerLocator(log)
        self.orient_loc = OrientLocator(log)
        self.tilt_enabled = True
        self.tilt_bad = 0
        self.tilt_sign = 1.0
        self.tilt_flipped = False
        self.last_tilt = None
        self.pose_mode = None        # 'state', 'wristcam', 'dead'
        self.dr = HOME_TCP.copy()
        self.rgb_idx = None          # (front_index, wrist_index) into reply.images
        self.depth_idx = None
        self.ended = False
        self.steps = 0
        self.n_obs = 0
        self.step_limit = None       # native step limit if a reply reports it
        self.remaining_rep = None    # (remaining, self.steps at that time)
        self.bp_mode = None          # 'tool', 'tool_swap', 'depth', 'plane'
        self.bad_pose_rounds = 0
        self.grip_sign = 1.0         # multiply gripper command (MCP: -1 open, +1 close)
        self.last_obs = None
        self.calls = 0
        self.good_sid_fn = None
        self.step_errors = 0
        self.p2p_offset = np.zeros(3)
        self.depth_scale = 1.0
        self.prefix = "plus_"

    # ------------------------------------------------------------ raw calls
    def T(self, name):
        return self.prefix + name

    def call(self, tool, **kw):
        self.calls += 1
        if time.time() - T0 > WALL_LIMIT:
            raise EpisodeEnded()
        if tool == self.T("step"):
            return self.ctx.call(tool, **kw)
        last = None
        for k in range(3):
            try:
                return self.ctx.call(tool, **kw)
            except Exception as ex:
                last = ex
                msg = str(ex).lower()
                if tool == self.T("pixel_to_position") or "no interactive episode" in msg or "ended" in msg:
                    break
                self.log("call %s failed (try %d): %r" % (tool, k, ex))
                time.sleep(0.5 * (k + 1))
        raise last

    def detect_prefix(self):
        for pre in ("plus_", "robomme_"):
            try:
                self.ctx.call(pre + "status")
                self.prefix = pre
                self.log("tool prefix: %s" % pre)
                return
            except Exception as ex:
                self.log("probe %sstatus failed: %r" % (pre, ex))
        self.prefix = "plus_"

    def status(self):
        try:
            r = Reply(self.call(self.T("status")))
            return r
        except Exception as ex:
            self.log("status failed: %r" % ex)
            return None

    # ------------------------------------------------------------ observe
    def observe(self):
        if self.ended:
            raise EpisodeEnded()
        raw = self.call(self.T("observe"))
        rep = Reply(raw)
        self.n_obs += 1
        self.note_limits(rep)
        if self.n_obs == 1:
            self._first_obs(rep, raw)
        if rep.episode_ended():
            self.log("observe reports episode ended")
            self.ended = True
        o = Obs(rep)
        self._assign_images(o)
        # pose
        p = None
        if self.pose_mode == "state":
            p = self.pose_loc.read(rep.meta)
        elif self.pose_mode == "wristcam":
            p = self.cam_loc.read(rep.meta)
        if p is not None:
            self.dr = p.copy()
        o.pos = self.dr.copy()
        o.fingers = self.fing_loc.read(rep.meta)
        o.R = self.orient_loc.read(rep.meta) if self.pose_mode == "state" else None
        if o.R is None and self.cam_loc.spec is not None and self.pose_mode in ("state", "wristcam"):
            o.R = self.cam_loc.read_R(rep.meta)
        self.last_obs = o
        return o

    def _first_obs(self, rep, raw):
        meta = rep.meta
        self.log("first obs: %d images, %d texts, meta keys %s" % (
            len(rep.images), len(rep.texts), list(meta.keys())[:40] if isinstance(meta, dict) else type(meta)))
        try:
            self.log("image labels: %s" % [(im["index"], None if im["arr"] is None else (im["arr"].shape, str(im["arr"].dtype)),
                                            im["label"][:80]) for im in rep.images])
        except Exception:
            pass
        self.log.dump("first_obs_meta.json", shrink(meta))
        self.log.dump("first_obs_texts.json", [t[:3000] for t in rep.texts])
        if self.pose_loc.discover(meta):
            self.pose_mode = "state"
        elif self.cam_loc.discover(meta):
            self.pose_mode = "wristcam"
        else:
            st = None
            self.pose_mode = "dead"
            self.log("POSE: falling back to dead reckoning")
        self.cam_loc.discover(meta) if self.pose_mode != "wristcam" else None
        self.fing_loc.discover(meta, self.pose_loc.spec if self.pose_mode == "state" else None)
        if self.pose_mode == "state":
            self.orient_loc.discover(meta, self.pose_loc.spec)

    def _assign_images(self, o):
        imgs = o.reply.images
        rgb = [im for im in imgs if im["arr"] is not None and im["arr"].ndim == 3 and im["arr"].shape[2] >= 3
               and im["arr"].dtype == np.uint8]
        dep = [im for im in imgs if im["arr"] is not None and (im["arr"].ndim == 2 or im["arr"].dtype != np.uint8)]
        if self.rgb_idx is None:
            fr, wr = _refs()
            front = wrist = None
            lab_f = [im for im in rgb if "front" in im["label"] and "depth" not in im["label"]]
            lab_w = [im for im in rgb if "wrist" in im["label"] and "depth" not in im["label"]]
            if lab_f and lab_w:
                front, wrist = lab_f[0], lab_w[0]
                how = "labels"
            elif len(rgb) >= 2:
                front, wrist = rgb[0], rgb[1]
                how = "order"
            elif len(rgb) == 1:
                front = rgb[0]
                how = "single"
            if fr is not None and len(rgb) >= 2:
                # verify by similarity to reference home images; choose best pair
                scores = []
                for a in rgb:
                    sa = _small(a["arr"])
                    scores.append((np.abs(sa - fr).mean() if sa is not None else 1e9,
                                   np.abs(sa - wr).mean() if sa is not None else 1e9))
                best = None
                for i in range(len(rgb)):
                    for j in range(len(rgb)):
                        if i != j:
                            s = scores[i][0] + scores[j][1]
                            if best is None or s < best[0]:
                                best = (s, i, j)
                pos_of = lambda im: [k for k, r in enumerate(rgb) if r is im][0]
                cur = (pos_of(front), pos_of(wrist))
                cs = scores[cur[0]][0] + scores[cur[1]][1]
                self.log("image ref scores %s; chosen by %s=%s (%.1f) best=%s" % (
                    [(round(a, 1), round(b, 1)) for a, b in scores], how, cur, cs, best))
                if best[0] + 5 < cs:
                    front, wrist = rgb[best[1]], rgb[best[2]]
                    how = "refs"
            self.rgb_idx = (front["index"] if front else None, wrist["index"] if wrist else None)
            self.log("image assignment (%s): front=%s wrist=%s; depth-like=%s" % (
                how, self.rgb_idx[0], self.rgb_idx[1], [(d["index"], d["arr"].shape, str(d["arr"].dtype)) for d in dep]))
            if dep:
                lf = [d for d in dep if "front" in d["label"]]
                lw = [d for d in dep if "wrist" in d["label"]]
                if lf or lw:
                    self.depth_idx = (lf[0]["index"] if lf else None, lw[0]["index"] if lw else None)
                else:
                    self.depth_idx = (dep[0]["index"], dep[1]["index"] if len(dep) > 1 else None)
        byidx = {im["index"]: im for im in imgs}
        fi, wi = self.rgb_idx
        if fi is not None and fi in byidx and byidx[fi]["arr"] is not None:
            o.front = byidx[fi]["arr"][..., :3]
        if wi is not None and wi in byidx and byidx[wi]["arr"] is not None:
            o.wrist = byidx[wi]["arr"][..., :3]
        if self.depth_idx:
            for k, attr in zip(self.depth_idx, ("front_depth", "wrist_depth")):
                if k is not None and k in byidx and byidx[k]["arr"] is not None:
                    d = np.asarray(byidx[k]["arr"], float)
                    if d.ndim == 3:
                        d = d[..., 0]
                    setattr(o, attr, d)

    # ------------------------------------------------------------ stepping
    def note_limits(self, rep):
        """Record the episode step limit / remaining steps when replies report them (format unknown)."""
        try:
            meta = rep.meta
            for v in find_keys(meta, ["max_steps", "step_limit", "max_episode_steps", "native_step_limit",
                                      "max_native_steps", "episode_step_limit"]):
                if isinstance(v, int) and not isinstance(v, bool) and 50 < v < 100000:
                    if self.step_limit != v:
                        self.log("step limit reported: %d" % v)
                    self.step_limit = v
                    break
            for v in find_keys(meta, ["remaining_steps", "steps_remaining", "remaining_native_steps",
                                      "native_steps_remaining", "remaining_step_budget"]):
                if isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 100000:
                    self.remaining_rep = (v, self.steps)
                    break
        except Exception:
            pass

    def remaining(self):
        if self.remaining_rep is not None:
            v, at = self.remaining_rep
            return v - (self.steps - at)
        if self.step_limit is not None:
            return self.step_limit - self.steps
        return None

    def step(self, rows):
        if self.ended:
            raise EpisodeEnded()
        rows = [[float(np.clip(x, -1, 1)) for x in r] for r in rows]
        for i in range(0, len(rows), 100):
            chunk = rows[i:i + 100]
            try:
                raw = self.call(self.T("step"), actions=chunk)
            except EpisodeEnded:
                raise
            except Exception as ex:
                self.step_errors += 1
                self.log("step error #%d: %r" % (self.step_errors, ex))
                st = None
                try:
                    st = Reply(self.ctx.call(self.T("status")))
                except Exception as ex2:
                    self.log("status after step error failed: %r" % ex2)
                    if "no interactive episode" in str(ex2).lower():
                        self.ended = True
                        raise EpisodeEnded()
                if st is not None and st.episode_ended():
                    self.ended = True
                    raise EpisodeEnded()
                if self.step_errors > 8:
                    raise
                time.sleep(0.5)
                return
            self.steps += len(chunk)
            for r in chunk:
                self.dr = self.dr + np.array(r[:3]) * POS_SCALE
            rep = Reply(raw)
            self.note_limits(rep)
            if rep.task_complete():
                self.log("step reply: task_complete true")
            if rep.episode_ended():
                self.ended = True
                self.log("episode ended after %d steps (task_complete=%s)" % (self.steps, rep.task_complete()))
                self.log.dump("final_step_meta.json", shrink(rep.meta))
                raise EpisodeEnded()

    def g(self, grip):
        return float(grip) * self.grip_sign

    def hold(self, grip, n):
        self.step([[0, 0, 0, 0, 0, 0, self.g(grip)]] * n)

    def move_to(self, target, grip, vmax=0.02, tol=0.004, rounds=14, max_chunk=8, label_=""):
        target = np.asarray(target, float).copy()
        target[2] = max(target[2], 0.0)
        o = self.observe()
        dist = None
        for r in range(rounds):
            p = o.pos
            d = target - p
            dist = float(np.linalg.norm(d))
            if dist < tol:
                return True, o
            n = int(np.clip(math.ceil(dist / vmax), 1, max_chunk))
            per = d / n if dist / n <= vmax else d / dist * vmax
            rot = self.tilt_rows(o, n)
            row = list(per / POS_SCALE) + list(rot) + [self.g(grip)]
            p_before = p.copy()
            self.step([row] * n)
            o = self.observe()
            if any(abs(x) > 0 for x in rot) and getattr(o, "R", None) is not None and self.last_tilt is not None:
                _, ang_now = tilt_correction(o.R)
                if ang_now > self.last_tilt + 0.005:
                    self.tilt_bad += 1
                    self.log("tilt correction round got worse (%.3f -> %.3f) bad=%d" % (self.last_tilt, ang_now, self.tilt_bad))
                    if self.tilt_bad == 1 and not self.tilt_flipped:
                        self.tilt_sign *= -1.0
                        self.tilt_flipped = True
                        self.tilt_bad = 0
                        self.log("tilt correction sign flipped")
                    elif self.tilt_bad >= 1 and self.tilt_flipped:
                        self.tilt_enabled = False
                        self.log("tilt correction disabled")
                else:
                    self.tilt_bad = 0
            moved = o.pos - p_before
            commanded = per * n
            if self.pose_mode in ("state", "wristcam") and np.linalg.norm(commanded) > 0.02:
                proj = float(np.dot(moved, commanded) / (np.linalg.norm(commanded) ** 2))
                if proj < 0.15:
                    self.bad_pose_rounds += 1
                    self.log("WARN pose barely moved (%s): proj=%.2f cmd=%s moved=%s" % (
                        self.pose_mode, proj, np.round(commanded, 3), np.round(moved, 3)))
                    if self.bad_pose_rounds >= 3:
                        self._downgrade_pose()
                else:
                    self.bad_pose_rounds = 0
        self.log("move_to %s: residual %.4f after %d rounds (target %s pos %s)" % (
            label_, dist, rounds, np.round(target, 3), np.round(o.pos, 3)))
        return dist is not None and dist < 3 * tol, o

    def tilt_rows(self, o, n):
        """Per-row (drx, dry, drz) to remove gripper tilt; self-disabling if it makes tilt worse."""
        if not self.tilt_enabled or getattr(o, "R", None) is None:
            return (0.0, 0.0, 0.0)
        try:
            w, ang = tilt_correction(o.R)
            if ang < math.radians(2.0) or ang > math.radians(30):
                return (0.0, 0.0, 0.0)
            self.last_tilt = ang
            if ang > 0.1:
                w = w / ang * 0.1
            per = self.tilt_sign * w / max(n, 1) / ROT_SCALE
            per[2] = 0.0
            per = np.clip(per, -0.2, 0.2)
            self.log("tilt %.1f deg -> correcting" % math.degrees(ang))
            return tuple(float(x) for x in per)
        except Exception:
            return (0.0, 0.0, 0.0)

    def _downgrade_pose(self):
        old = self.pose_mode
        if self.pose_mode == "state" and self.cam_loc.spec is not None:
            self.pose_mode = "wristcam"
        else:
            self.pose_mode = "dead"
        self.bad_pose_rounds = 0
        self.log("POSE source downgraded %s -> %s" % (old, self.pose_mode))

    def rotate_yaw(self, dyaw, grip):
        n = max(1, int(math.ceil(abs(dyaw) / 0.15)))
        row = [0, 0, 0, 0, 0, dyaw / n / ROT_SCALE, self.g(grip)]
        self.step([row] * n)

    # ------------------------------------------------------------ 3-D back-projection
    def backproject(self, o, cam, pix):
        pix = [(float(u), float(v)) for u, v in pix]
        if not pix:
            return np.zeros((0, 3))
        if self.bp_mode is None:
            self._choose_bp_mode(o)
        mode = self.bp_mode
        if mode in ("tool", "tool_swap"):
            try:
                return self._bp_tool(o, cam, pix, swap=(mode == "tool_swap"))
            except Exception as ex:
                self.log("pixel_to_position failed: %r" % ex)
        if cam == "front":
            if o.front_depth is not None and mode == "depth":
                return backproject_depth(o.front_depth * self.depth_scale, FRONT_K, FRONT_E, pix)
            return None  # caller handles plane fallback
        if mode == "depth" and o.wrist_depth is not None and self.cam_loc.spec is not None:
            try:
                path, inv = self.cam_loc.spec
                from mcpio import get_path
                v = get_path(o.meta, path)
                nl = numeric_list(v)
                M = np.array(nl).reshape(-1, 4) if nl else np.array(v, float)
                T = np.eye(4); T[:M.shape[0]] = M[:4]
                E = T if inv else np.linalg.inv(T)   # world->cam
                return backproject_depth(o.wrist_depth * self.depth_scale, WRIST_K, E, pix)
            except Exception as ex:
                self.log("wrist local depth failed %r" % ex)
        return None

    def _bp_tool(self, o, cam, pix, swap=False):
        out = []
        for i in range(0, len(pix), 32):
            chunk = pix[i:i + 32]
            sel = [{"camera": cam, "u": (v if swap else u), "v": (u if swap else v)} for u, v in chunk]
            raw = None
            err = None
            cands = []
            for c in ([self.good_sid_fn(o)] if self.good_sid_fn else []) + [o.step_id, self.steps]:
                if c is not None and c not in cands:
                    cands.append(c)
            for sid in cands:
                args = {"selections": sel, "depth_window_radius": 0, "observation_step_id": int(sid)}
                try:
                    raw = self.call(self.T("pixel_to_position"), **args)
                    if self.good_sid_fn is None:
                        if sid == o.step_id:
                            self.good_sid_fn = lambda ob: ob.step_id
                        else:
                            self.good_sid_fn = lambda ob: self.steps
                        self.log("p2p step-id source: %s" % ("obs" if sid == o.step_id else "own step counter"))
                    break
                except Exception as ex:
                    err = ex
            if raw is None:
                raise RuntimeError("p2p failed for all step ids %s: %r" % (cands, err))
            rep = Reply(raw)
            pts = parse_points(rep.meta, len(chunk)) + self.p2p_offset
            if self.calls < 40 and i == 0:
                self.log.dump("p2p_reply_%s.json" % cam, shrink(rep.meta))
            out.append(pts)
        return np.concatenate(out, 0)

    def _choose_bp_mode(self, o):
        # probe on table pixels of the front image with known calibration
        probe = [(128.0, 200.0), (60.0, 150.0), (200.0, 120.0), (128.0, 90.0)]
        for swap in (False, True):
            try:
                P = self._bp_tool(o, "front", probe, swap=swap)
                ok = np.isfinite(P).all(1)
                if ok.sum() >= 2:
                    for off in (np.zeros(3), ROBOT_BASE):
                        uv = project_front(P[ok] + off)
                        err = np.abs(uv - np.array(probe)[ok]).max(1)
                        self.log("p2p probe swap=%s off=%s pts=%s reproj_err=%s" % (
                            swap, off.tolist(), np.round(P, 3).tolist(), np.round(err, 1).tolist()))
                        if np.median(err) < 4.0:
                            self.bp_mode = "tool_swap" if swap else "tool"
                            self.p2p_offset = off
                            self.log("backprojection mode: %s offset %s" % (self.bp_mode, off.tolist()))
                            return
            except Exception as ex:
                self.log("p2p probe error swap=%s: %r" % (swap, ex))
        # local depth
        if o.front_depth is not None:
            d = o.front_depth
            ref = 0.446  # metres at centre pixel (table, fixed camera)
            c = float(np.median(d[124:132, 124:132]))
            for sc in (1.0, 0.001, 0.0001):
                if c > 0 and abs(c * sc - ref) < 0.05:
                    self.depth_scale = sc
                    self.bp_mode = "depth"
                    self.log("backprojection mode: local depth scale %g" % sc)
                    return
        self.bp_mode = "plane"
        self.log("backprojection mode: PLANE fallback")


# ============================================================ instruction parsing
WORDNUM = {"one": 1, "once": 1, "two": 2, "twice": 2, "three": 3, "thrice": 3, "four": 4, "five": 5,
           "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}


def parse_instruction(s):
    s0 = (s or "").lower()
    color = None
    m = re.search(r"pick up the (\w+) cube", s0)
    if m and m.group(1) in COLORS:
        color = m.group(1)
    else:
        found = [(s0.find(c), c) for c in COLORS if c in s0]
        if found:
            color = sorted(found)[0][1]
    count = None
    m = re.search(r"(\w+)\s+times", s0)
    if m:
        w = m.group(1)
        if w.isdigit():
            count = int(w)
        elif w in WORDNUM:
            count = WORDNUM[w]
    if count is None:
        for w, n in WORDNUM.items():
            if re.search(r"\b%s\b" % w, s0) and w in ("once", "twice", "thrice"):
                count = n
    if count is None and ("put it down" in s0 or "place it" in s0):
        count = 1
    first = "right"
    ir, il = s0.find("right"), s0.find("left")
    if ir >= 0 and il >= 0 and il < ir:
        first = "left"
    return color, count, first


# ============================================================ perception on live obs
def scene_from_obs(robot, o, color, log):
    def bp(pix):
        P = robot.backproject(o, "front", pix)
        if P is None:
            return None
        return P

    test = bp([(128.0, 200.0)])
    if test is None:
        # plane fallback: emulate depth by intersecting with plausible planes
        log("scene: using plane fallback")
        return scene_plane_fallback(o.front, color)
    return detect_scene(o.front, color, lambda pix: bp(pix))


def scene_plane_fallback(front, color):
    out = {"cube": None, "targets": [], "button": None, "whites": [], "cubes_all": []}
    m = color_mask(front, color)
    comps = [c for c in label(m) if len(c[0]) >= 15]
    if comps:
        ys, xs = comps[0]
        # upper part of the blob is the top face; intersect with z=0.04
        sel = ys <= np.percentile(ys, 45)
        P = front_ray_plane(list(zip(xs[sel], ys[sel])), 0.04)
        out["cube"] = np.array([np.nanmean(P[:, 0]), np.nanmean(P[:, 1]), 0.04])
        out["cube_px"] = (float(xs.mean()), float(ys.mean()))
    wm = white_mask(front)
    comps = [c for c in label(wm) if len(c[0]) >= 12]
    ws = []
    for ys, xs in comps[:12]:
        P = front_ray_plane(list(zip(xs, ys)), 0.0)
        med = np.nanmedian(P, 0)
        if med[0] < -0.42 or med[0] > 0.35 or abs(med[1]) > 0.45:
            continue
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        ar = (x1 - x0 + 1) / (y1 - y0 + 1)
        ws.append({"n": len(ys), "xyz": med, "ar": ar, "px": (float(xs.mean()), float(ys.mean())),
                   "bbox": (int(x0), int(y0), int(x1), int(y1)), "zmax": 0.0, "pix": (ys, xs)})
    ws = sorted(ws, key=lambda w: -w["n"])[:3]
    if len(ws) == 3:
        ws.sort(key=lambda w: w["ar"])
        b = ws[0]
        ys, xs = b["pix"]
        sel = ys <= np.percentile(ys, 50)
        P = front_ray_plane(list(zip(xs[sel], ys[sel])), 0.034)
        b["xyz"] = np.array([np.nanmean(P[:, 0]), np.nanmean(P[:, 1]), 0.034])
        out["button"] = b
        out["targets"] = ws[1:]
    else:
        out["targets"] = ws[:2]
    out["whites"] = ws
    return out


def target_pixels(front, tgt):
    """Pixels of a target disk (white component pixels around bbox)."""
    x0, y0, x1, y1 = tgt["bbox"]
    return x0, y0, x1, y1


def target_is_red(front, tgt):
    x0, y0, x1, y1 = tgt["bbox"]
    reg = front[max(0, y0 - 1):y1 + 2, max(0, x0 - 1):x1 + 2]
    if reg.size == 0:
        return False, 0.0
    frac = float(color_mask(reg, "red").mean())
    return frac > 0.15, frac


def wrist_component(wrist, color, prefer=(140.0, 150.0), min_px=30):
    m = color_mask(wrist, color)
    comps = [c for c in label(m) if len(c[0]) >= min_px]
    if not comps:
        return None
    best = None
    for ys, xs in comps:
        d = math.hypot(xs.mean() - prefer[0], ys.mean() - prefer[1])
        score = d - 0.02 * len(ys)
        if best is None or score < best[0]:
            best = (score, ys, xs)
    return best[1], best[2]


def held_visual(wrist, color):
    if wrist is None:
        return None
    frac = float(color_mask(wrist, color)[120:256, 40:216].mean())
    return frac


# ============================================================ task phases
class Task:
    def __init__(self, ctx):
        self.log = Logger()
        self.robot = Robot(ctx, self.log)
        self.color = None
        self.count = None
        self.first = "right"
        self.scene = None
        self.yaw_sign = 1.0
        self.grasp_attempts = 0
        self.pick_xy = None
        self.tracker = None
        self.visits = []

    # --------------------------------------------------------
    def run(self):
        log, R = self.log, self.robot
        R.detect_prefix()
        st = R.status()
        if st is not None:
            log("status meta: %s" % json.dumps(shrink(st.meta))[:3000])
            self.log.dump("status_meta.json", shrink(st.meta))
        o = R.observe()
        instr = o.reply.instruction()
        if instr is None and st is not None:
            instr = st.instruction()
        log("instruction: %r" % instr)
        self.color, self.count, self.first = parse_instruction(instr)
        log("parsed: color=%s count=%s first=%s" % (self.color, self.count, self.first))
        if o.front is not None:
            self.log.image("front_start.png", o.front)
        if o.wrist is not None:
            self.log.image("wrist_start.png", o.wrist)
        log("start pos %s fingers %s step_id %s" % (np.round(o.pos, 4), o.fingers, o.step_id))
        if self.color is None:
            self.color = self._guess_color(o)
            log("color guessed: %s" % self.color)
        if self.count is None:
            self.count = 3
            log("count unknown: default 3")

        self.scene = self.perceive(o)
        self.check_gripper_convention()
        ok = self.grasp_with_retries()
        if not ok:
            log("grasp failed after retries; continuing anyway")
        self.swing()
        self.place()
        self.press_button()
        log("done; steps=%d calls=%d" % (R.steps, R.calls))

    def _guess_color(self, o):
        best = ("red", 0)
        for c in COLORS:
            n = int(color_mask(o.front, c).sum()) if o.front is not None else 0
            if n > best[1]:
                best = (c, n)
        return best[0]

    # --------------------------------------------------------
    def perceive(self, o):
        log = self.log
        sc = scene_from_obs(self.robot, o, self.color, log)
        tg = [t for t in sc["targets"]]
        log("scene: cube=%s targets=%s button=%s whites=%d" % (
            None if sc["cube"] is None else np.round(sc["cube"], 3),
            [np.round(t["xyz"], 3).tolist() for t in tg],
            None if sc["button"] is None else np.round(sc["button"]["xyz"], 3).tolist(), len(sc["whites"])))
        if sc.get("button") is not None:
            try:
                cap = self.button_cap(o, sc["button"])
                if cap is not None:
                    log("button cap: %s -> %s" % (np.round(sc["button"]["xyz"][:2], 3), np.round(cap, 3)))
                    sc["button"]["xyz"] = np.array([cap[0], cap[1], 0.034])
            except EpisodeEnded:
                raise
            except Exception as ex:
                log("button cap error %r" % ex)
        if len(tg) == 2:
            tg.sort(key=lambda t: t["xyz"][1])
            if not (tg[0]["xyz"][1] < 0 < tg[1]["xyz"][1]) or tg[1]["xyz"][1] - tg[0]["xyz"][1] < 0.10:
                log("target pair implausible (y %.3f, %.3f); searching again" % (tg[0]["xyz"][1], tg[1]["xyz"][1]))
                tg = tg[:1] if abs(tg[0]["xyz"][1]) > abs(tg[1]["xyz"][1]) else tg[1:]
        if len(tg) == 2:
            sc["right"], sc["left"] = tg[0], tg[1]
        else:
            sc["right"] = sc["left"] = None
            for i, w in enumerate(sc["whites"]):
                log("  white %d: n=%d xyz=%s zmax=%.3f" % (i, w["n"], np.round(w["xyz"], 3), w["zmax"]))
            pair = self.targets_fallback(o, sc, tg)
            if pair is not None:
                sc["right"], sc["left"] = pair
                return sc
            # if 3 whites but classification failed, take the two flattest as targets
            ws = sorted(sc["whites"], key=lambda w: w["zmax"])
            if sc["button"] is not None and len(ws) < 3:
                bxy = np.array(sc["button"]["xyz"][:2])
                ws = [w for w in ws if np.linalg.norm(np.array(w["xyz"][:2]) - bxy) > 0.04]
            if len(ws) >= 3:
                t2 = sorted(ws[:2], key=lambda t: t["xyz"][1])
                sc["right"], sc["left"] = t2
                if sc["button"] is None:
                    b = dict(ws[2]); b["xyz"] = np.array([b.get("top", b["xyz"])[0], b.get("top", b["xyz"])[1], 0.034])
                    sc["button"] = b
            elif len(ws) == 2:
                t2 = sorted(ws, key=lambda t: t["xyz"][1])
                sc["right"], sc["left"] = t2
        return sc

    def targets_fallback(self, o, sc, tg):
        """Fewer than two targets found: use the colour-tolerant flat-blob search (tracking.py)."""
        log = self.log
        try:
            cands = flat_white_candidates(o.front, self._bpf(o), o.pos)
        except EpisodeEnded:
            raise
        except Exception as ex:
            log("targets fallback error %r" % ex)
            return None
        b = sc.get("button")
        bxy = None if b is None else np.array(b["xyz"][:2])
        cube = sc.get("cube")
        ws = []
        for c in cands:
            if c["n"] < 10:
                continue
            if bxy is not None and np.linalg.norm(c["xy"] - bxy) < 0.045:
                continue
            if cube is not None and np.linalg.norm(c["xy"] - np.array(cube[:2])) < 0.03:
                continue
            ws.append({"xyz": np.array([c["xy"][0], c["xy"][1], 0.009]), "bbox": c["bbox"], "n": c["n"], "zmax": 0.009})
        # keep already-found targets, add candidates not duplicating them
        have = list(tg)
        for w in sorted(ws, key=lambda w: -w["n"]):
            if all(np.linalg.norm(w["xyz"][:2] - np.array(t["xyz"][:2])) > 0.05 for t in have):
                have.append(w)
        if len(have) < 2:
            log("targets fallback: only %d candidates" % len(have))
            return None
        best = None
        for i in range(len(have)):
            for j in range(len(have)):
                if i == j:
                    continue
                r, l = have[i], have[j]
                if not (r["xyz"][1] < 0 < l["xyz"][1]):
                    continue
                score = (l["xyz"][1] - r["xyz"][1]) + 0.3 * ((r in tg) + (l in tg)) + 0.0005 * min(r["n"], l["n"])
                if best is None or score > best[0]:
                    best = (score, r, l)
        if best is None:
            log("targets fallback: no right/left pair among %d" % len(have))
            return None
        log("targets fallback: right %s left %s" % (np.round(best[1]["xyz"][:2], 3), np.round(best[2]["xyz"][:2], 3)))
        return best[1], best[2]

    def button_cap(self, o, b):
        """Centre of the button cap: highest back-projected points around the button blob."""
        if self.robot.bp_mode == "plane" or b.get("bbox") is None:
            return None
        x0, y0, x1, y1 = b["bbox"]
        pix = [(float(u), float(v)) for v in range(max(0, y0 - 6), min(255, y1 + 3) + 1, 2)
               for u in range(max(0, x0 - 3), min(255, x1 + 4) + 1, 2)]
        if not pix or len(pix) > 400:
            return None
        P = self.robot.backproject(o, "front", pix)
        if P is None:
            return None
        P = P[np.isfinite(P).all(1)]
        cxy = np.array(b["xyz"][:2])
        P = P[np.linalg.norm(P[:, :2] - cxy, axis=1) < 0.05]
        if len(P) < 5:
            return None
        zt = P[:, 2].max()
        if not (0.02 < zt < 0.07):
            return None
        top = P[P[:, 2] > zt - 0.004]
        if len(top) < 3:
            return None
        xy = top[:, :2].mean(0)
        if np.linalg.norm(xy - cxy) > 0.03:
            return None
        return xy

    def wrist_cube(self, o, fx, fy):
        """Wrist-view component of the target cube, verified by depth (top face at ~0.04 m)."""
        m = color_mask(o.wrist, self.color)
        comps = [c for c in label(m) if len(c[0]) >= 30]
        if not comps:
            return None
        comps.sort(key=lambda c: math.hypot(c[1].mean() - 140.0, c[0].mean() - 150.0) - 0.02 * len(c[0]))
        comps = comps[:3]
        if self.robot.bp_mode == "plane":
            return comps[0]
        pix, owner = [], []
        for k, (ys, xs) in enumerate(comps):
            for p in sample_pixels(ys, xs, 10):
                pix.append(p)
                owner.append(k)
        P = self.robot.backproject(o, "wrist", pix)
        if P is None or len(P) != len(pix):
            return comps[0]
        owner = np.array(owner)
        for k, c in enumerate(comps):
            Q = P[owner == k]
            Q = Q[np.isfinite(Q).all(1)]
            if len(Q) < 3:
                continue
            zmax = np.percentile(Q[:, 2], 90)
            xy = Q[Q[:, 2] > zmax - 0.008][:, :2].mean(0)
            if 0.025 < zmax < 0.07 and np.linalg.norm(xy - np.array([fx, fy])) < 0.05:
                return c
            self.log("wrist comp %d rejected: zmax %.3f xy %s" % (k, zmax, np.round(xy, 3)))
        return None

    def check_gripper_convention(self):
        """Open command must not close the gripper; detect inverted convention."""
        R, log = self.robot, self.log
        o0 = R.last_obs
        R.hold(-1, 4)
        o1 = R.observe()
        f0, f1 = o0.fingers, o1.fingers
        dark = lambda w: None if w is None else float((w[190:256, 96:160].astype(int).max(-1) < 80).mean())
        log("gripper check: fingers %s -> %s, dark %s -> %s" % (f0, f1, dark(o0.wrist), dark(o1.wrist)))
        inverted = False
        if f1 is not None and f0 is not None:
            inverted = f1 < f0 - 0.01
        elif o1.wrist is not None and o0.wrist is not None:
            inverted = dark(o1.wrist) > 0.05 and dark(o0.wrist) < 0.02
        if inverted:
            R.grip_sign = -1.0
            log("GRIPPER convention inverted; flipping")
            R.hold(-1, 8)

    # --------------------------------------------------------
    def grasp_with_retries(self):
        for attempt in range(3):
            if self.grasp_attempts >= 5:
                self.log("grasp attempt cap reached")
                return False
            self.grasp_attempts += 1
            try:
                if self.grasp(attempt):
                    return True
            except EpisodeEnded:
                raise
            except Exception as ex:
                self.log("grasp attempt %d exception: %r\n%s" % (attempt, ex, traceback.format_exc()))
            # recover: open, lift, move away from view, re-perceive
            R = self.robot
            try:
                R.hold(-1, 6)
                o = R.observe()
                R.move_to([o.pos[0], o.pos[1], 0.25], -1, vmax=0.03, label_="retreat-up")
                R.move_to([-0.06, 0.0, 0.40], -1, vmax=0.04, label_="retreat-home")
                o = R.observe()
                sc = self.perceive(o)
                if sc["cube"] is not None:
                    self.scene["cube"] = sc["cube"]
                if sc.get("right") is not None and sc.get("left") is not None:
                    self.scene["right"], self.scene["left"] = sc["right"], sc["left"]
                if sc.get("button") is not None:
                    self.scene["button"] = sc["button"]
            except EpisodeEnded:
                raise
            except Exception as ex:
                self.log("recover exception %r" % ex)
        return False

    def grasp(self, attempt):
        R, log = self.robot, self.log
        cube = self.scene["cube"]
        if cube is None:
            log("no cube detected")
            return False
        cx, cy = float(cube[0]), float(cube[1])
        log("grasp attempt %d: cube at %.3f %.3f" % (attempt, cx, cy))
        R.move_to([cx, cy, HOVER_Z + 0.03], -1, vmax=0.04, tol=0.01, label_="approach")
        R.move_to([cx, cy, HOVER_Z], -1, vmax=0.02, tol=0.004, label_="hover")
        # wrist refinement
        prev_angle = None
        fx, fy = cx, cy
        prev_cand = None
        xy_ok = True
        for it in range(6):
            o = R.observe()
            if o.wrist is None:
                break
            comp = self.wrist_cube(o, fx, fy)
            if comp is None:
                log("wrist: cube not visible (it %d)" % it)
                break
            ys, xs = comp
            ang = square_angle(xs, ys)
            P = R.backproject(o, "wrist", sample_pixels(ys, xs, 32))
            new_xy = None
            if P is not None:
                P = P[np.isfinite(P).all(1)]
                if len(P) >= 4:
                    zmax = P[:, 2].max()
                    top = P[P[:, 2] > zmax - 0.008]
                    cand = top[:, :2].mean(0)
                    if np.linalg.norm(cand - np.array([fx, fy])) < 0.04 and 0.0 < zmax < 0.08 and xy_ok:
                        new_xy = cand
                        if prev_cand is not None and np.linalg.norm(cand - prev_cand) > 0.010:
                            # a static cube must not move with the arm: measurement inconsistent
                            log("wrist xy inconsistent (%.4f m jump); reverting to front estimate" %
                                np.linalg.norm(cand - prev_cand))
                            xy_ok = False
                            new_xy = np.array([fx, fy])
                        prev_cand = cand
            log("wrist it %d: px=(%.0f,%.0f) n=%d angle=%.1f xy=%s pos=%s" % (
                it, xs.mean(), ys.mean(), len(ys), ang, None if new_xy is None else np.round(new_xy, 4), np.round(o.pos, 4)))
            if it == 0:
                self.log.image("wrist_hover_%d.png" % attempt, o.wrist)
            if prev_angle is not None and abs(prev_angle) > 4 and abs(prev_angle) < 38:
                wrong = (2 * prev_angle + 45.0) % 90.0 - 45.0
                if abs(ang - wrong) + 2 < abs(ang):
                    self.yaw_sign *= -1
                    log("yaw sign flipped -> %s (prev %.1f now %.1f)" % (self.yaw_sign, prev_angle, ang))
            moved = False
            if abs(ang) > 2.5:
                R.rotate_yaw(-self.yaw_sign * math.radians(ang), -1)
                prev_angle = ang
                moved = True
            else:
                prev_angle = None
            if new_xy is not None:
                err = np.linalg.norm(new_xy - np.array([cx, cy])) if it > 0 else 1.0
                cx, cy = float(new_xy[0]), float(new_xy[1])
                pe = np.linalg.norm(o.pos[:2] - new_xy)
                if pe > 0.003:
                    R.move_to([cx, cy, HOVER_Z], -1, vmax=0.02, tol=0.003, rounds=4, label_="hover-refine")
                    moved = True
            if not moved:
                break
        self.scene["cube"] = np.array([cx, cy, 0.04])
        self.pick_xy = np.array([cx, cy])
        # descend
        R.move_to([cx, cy, 0.06], -1, vmax=0.025, tol=0.005, label_="descend1")
        R.move_to([cx, cy, GRASP_Z], -1, vmax=0.01, tol=0.004, rounds=8, label_="descend2")
        R.hold(+1, 12)
        o = R.observe()
        log("closed: fingers=%s pos=%s" % (o.fingers, np.round(o.pos, 4)))
        R.move_to([cx, cy, HOVER_Z], +1, vmax=0.02, tol=0.008, label_="lift")
        o = R.observe()
        hv = held_visual(o.wrist, self.color)
        f = o.fingers
        log("lifted: fingers=%s held_visual=%s pos=%s" % (f, hv, np.round(o.pos, 4)))
        if o.wrist is not None:
            self.log.image("wrist_lift_%d.png" % attempt, o.wrist)
        if f is not None:
            held = 0.006 < f < 0.036
        elif hv is not None:
            held = hv > 0.15
        else:
            held = True
        log("grasp verdict: %s" % held)
        return bool(held)

    # --------------------------------------------------------
    def _bpf(self, o):
        R = self.robot
        if R.bp_mode == "plane":
            return None
        def f(pix):
            P = R.backproject(o, "front", pix)
            return P
        return f

    def swing(self):
        R, log = self.robot, self.log
        Rt, Lt = self.scene.get("right"), self.scene.get("left")
        if Rt is None or Lt is None:
            log("targets missing; cannot swing")
            return
        b = self.scene.get("button")
        self.tracker = TargetTracker(Rt, Lt, None if b is None else b["xyz"], log)
        a, bname = ("right", "left") if self.first == "right" else ("left", "right")
        seq = []
        for i in range(self.count):
            seq += [(a, bname, 2 * i), (bname, a, 2 * i + 1)]
        # rise/approach height
        o = R.observe()
        if o.pos[2] < SWING_Z - 0.01:
            R.move_to([o.pos[0], o.pos[1], SWING_Z + 0.02], +1, vmax=0.02, tol=0.01, label_="pre-swing")
        self.visits = []
        for name, other, k in seq:
            for attempt in range(3):
                o = R.observe()
                if not self.is_held(o) and self.grasp_attempts < 5:
                    log("cube not held before leg %d (%s) -> regrasp" % (k, name))
                    self.regrasp()
                r = self.pursue(name, other, k)
                if r != "dropped":
                    break
            self.visits.append((name, r))
        log("visits: %s" % self.visits)

    def pursue(self, name, other, k):
        """Chase the (possibly moving) target until it flashes red (visit registered)."""
        R, log, tr = self.robot, self.log, self.tracker
        close = 0
        z_t = SWING_Z
        lowered = False
        red_seen = False
        search, search_c, searched = None, None, False
        t0 = R.steps
        o = None
        for it in range(130):
            o = R.observe()
            try:
                res, cands = tr.update(o.front, self._bpf(o), o.pos)
            except EpisodeEnded:
                raise
            except Exception as ex:
                log("tracker error %r" % ex)
                res, cands = {}, []
            txy = tr.xy[name]
            d = txy - o.pos[:2]
            dist = float(np.linalg.norm(d))
            if search is not None and (red_seen or np.linalg.norm(txy - search_c) > 0.03):
                log("leg %d: search ended (%s)" % (k, "red seen" if red_seen else "track moved to %s" % np.round(txy, 3)))
                search, close = None, 0
            rd = tr.red(o.front, name, o.pos)
            ro = tr.red(o.front, other, o.pos)
            if it % 4 == 0 or rd > 0.2:
                log("leg %d %s it %d: pos %s tgt %s dist %.3f red %.2f/%.2f seen=%s ncand=%d" % (
                    k, name, it, np.round(o.pos, 3), np.round(txy, 3), dist, rd, ro, res.get(name), len(cands)))
            if rd > RED_THR and dist < 0.06 and (k == 0 or ro < RED_THR or rd > ro + 0.1):
                sr = tr.sred(o.front, name, o.pos)
                if sr < 0.1:
                    if not red_seen:
                        log("leg %d: %s red %.2f (surround %.2f) at dist %.3f" % (k, name, rd, sr, dist))
                    red_seen = True
                elif it % 2 == 0:
                    log("leg %d: %s red %.2f ignored: surround red %.2f (light patch?)" % (k, name, rd, sr))
            # a red sighting alone may be the held cube or a light patch: also be at the centre
            if red_seen and dist < 0.02:
                log("leg %d: %s visited (red seen, dist %.3f) after %d steps" % (k, name, dist, R.steps - t0))
                self.log.image("front_visit_%02d.png" % k, o.front)
                return "visited"
            if it % 3 == 2 and not self.is_held(o):
                log("leg %d: cube dropped (fingers %s)" % (k, o.fingers))
                return "dropped"
            if search is None:
                if dist < 0.012:
                    close += 1
                if close >= 3 and not lowered:
                    z_t = SWING_Z - 0.02
                    lowered = True
                    log("leg %d: close but no red; lowering to %.3f" % (k, z_t))
                if close >= 7 and not searched and not self.budget_tight(k):
                    # the target may have hopped while hidden behind the arm: circle the spot once
                    searched = True
                    search_c = txy.copy()
                    a0 = math.atan2(o.pos[1] - txy[1], o.pos[0] - txy[0])
                    search = [search_c + SEARCH_R * np.array([math.cos(a0 + 2 * math.pi * j / 10),
                                                              math.sin(a0 + 2 * math.pi * j / 10)]) for j in range(11)]
                    log("leg %d: no red after %d close observations; circling %s r=%.2f" % (
                        k, close, np.round(search_c, 3), SEARCH_R))
                    self.log.image("front_novisit_%02d.png" % k, o.front)
                elif close >= 7:
                    log("leg %d: no red seen after search; moving on" % k)
                    return "assumed"
            if search is not None:
                while search and np.linalg.norm(search[0] - o.pos[:2]) < 0.012:
                    search.pop(0)
                if not search:
                    log("leg %d: search circle done, no red; moving on" % k)
                    return "assumed"
                d = search[0] - o.pos[:2]
                dist = float(np.linalg.norm(d)) + 0.06  # keep moderate speed / step counts
            vec = np.array([d[0], d[1], z_t - o.pos[2]])
            L = float(np.linalg.norm(vec))
            vmax = SWING_V if dist > 0.05 else 0.01
            nmax = 3 if dist > 0.08 else 2
            if L < 0.002:
                R.hold(+1, 1)
                continue
            n = int(np.clip(math.ceil(L / vmax), 1, nmax))
            per = vec / n if L / n <= vmax else vec / L * vmax
            rot = R.tilt_rows(o, n)
            R.step([list(per / POS_SCALE) + list(rot) + [R.g(+1)]] * n)
        log("leg %d: pursuit iteration cap" % k)
        return "timeout"

    def budget_tight(self, k):
        """True when the remaining native steps cannot afford a search circle on this leg."""
        rem = self.robot.remaining()
        if rem is None:
            return False
        legs_left = 2 * self.count - k - 1
        need = 45 * legs_left + 200 + 30
        tight = rem < need
        if tight:
            self.log("leg %d: budget tight (remaining %d < %d); skipping search" % (k, rem, need))
        return tight

    def is_held(self, o):
        f = o.fingers
        if f is not None:
            return 0.006 < f < 0.036
        hv = held_visual(o.wrist, self.color)
        if hv is not None:
            return hv > 0.12
        return True

    def regrasp(self):
        R = self.robot
        R.hold(-1, 6)
        o = R.observe()
        R.move_to([o.pos[0], o.pos[1], 0.25], -1, vmax=0.03, tol=0.01, label_="regrasp-up")
        R.move_to([-0.06, 0.0, 0.40], -1, vmax=0.04, tol=0.01, label_="regrasp-home")
        o = R.observe()
        sc = self.perceive(o)
        if sc["cube"] is not None:
            self.scene["cube"] = sc["cube"]
        self.grasp_with_retries()

    def _putdown_xy(self):
        pick = self.pick_xy
        o = self.robot.last_obs
        avoid = []
        tr = getattr(self, "tracker", None)
        if tr is not None:
            avoid += [tr.xy["right"], tr.xy["left"]]
        else:
            for k in ("right", "left"):
                if self.scene.get(k) is not None:
                    avoid.append(np.array(self.scene[k]["xyz"][:2]))
        b = self.scene.get("button")
        if b is not None:
            avoid.append(np.array(b["xyz"][:2]))
        def clear(p, r=0.09):
            return all(np.linalg.norm(p - a) > r for a in avoid)
        if pick is not None and clear(pick):
            return pick, "pick location"
        best = None
        for x in np.arange(-0.30, 0.01, 0.03):
            for y in np.arange(-0.24, 0.25, 0.03):
                p = np.array([x, y])
                if clear(p, 0.11):
                    dd = np.linalg.norm(p - o.pos[:2]) if o is not None else 0
                    if best is None or dd < best[0]:
                        best = (dd, p)
        if best is not None:
            return best[1], "clear grid spot"
        return o.pos[:2].copy(), "current spot"

    def place(self):
        R, log = self.robot, self.log
        o = R.observe()
        R.move_to([o.pos[0], o.pos[1], TRAVEL_Z], +1, vmax=0.02, tol=0.01, label_="place-rise")
        xy, why = self._putdown_xy()
        log("put down at %s (%s)" % (np.round(xy, 3), why))
        R.move_to([xy[0], xy[1], TRAVEL_Z], +1, vmax=0.025, tol=0.008, label_="place-travel")
        R.move_to([xy[0], xy[1], PLACE_Z], +1, vmax=0.015, tol=0.005, label_="place-lower")
        R.hold(-1, 10)
        o = R.observe()
        log("released: fingers=%s pos=%s" % (o.fingers, np.round(o.pos, 3)))
        R.move_to([xy[0], xy[1], PLACE_Z + 0.06], -1, vmax=0.02, tol=0.01, label_="place-up")
        o = R.observe()
        self.log.image("front_placed.png", o.front)

    def press_button(self):
        R, log = self.robot, self.log
        b = self.scene.get("button")
        if b is None:
            o = R.observe()
            sc = self.perceive(o)
            b = sc.get("button")
        if b is None:
            log("no button found")
            return
        bx, by = float(b["xyz"][0]), float(b["xyz"][1])
        R.move_to([bx, by, HOVER_Z], -1, vmax=0.03, tol=0.004, label_="button-hover")
        # refine with wrist view (gray cylinder / white base, tall points)
        try:
            o = R.observe()
            if o.wrist is not None:
                wm = white_mask(o.wrist, vmin=110, smax=40)
                wm[175:, :] = False  # gripper region
                comps = [c for c in label(wm) if len(c[0]) >= 40]
                best = None
                for ys, xs in comps:
                    d = math.hypot(xs.mean() - 140, ys.mean() - 150)
                    if best is None or d < best[0]:
                        best = (d, ys, xs)
                if best is not None:
                    ys, xs = best[1], best[2]
                    P = R.backproject(o, "wrist", sample_pixels(ys, xs, 32))
                    if P is not None:
                        P = P[np.isfinite(P).all(1)]
                        topP = P[P[:, 2] > 0.022] if len(P) else P
                        if len(topP) >= 4:
                            nxy = topP[:, :2].mean(0)
                            log("button wrist refine: %s -> %s (n=%d)" % (np.round([bx, by], 4), np.round(nxy, 4), len(topP)))
                            if np.linalg.norm(nxy - np.array([bx, by])) < 0.03:
                                bx, by = float(nxy[0]), float(nxy[1])
                                R.move_to([bx, by, HOVER_Z], -1, vmax=0.02, tol=0.003, rounds=4, label_="button-refine")
                self.log.image("wrist_button.png", o.wrist)
        except EpisodeEnded:
            raise
        except Exception as ex:
            log("button refine error %r" % ex)
        R.hold(+1, 10)
        R.move_to([bx, by, 0.06], +1, vmax=0.02, tol=0.005, label_="button-pre")
        # press: push down steadily
        o = R.observe()
        zs = []
        for k in range(6):
            dz = PRESS_Z - o.pos[2]
            dxy = np.array([bx, by]) - o.pos[:2]
            n = 3
            row = [dxy[0] / n / POS_SCALE, dxy[1] / n / POS_SCALE, float(np.clip(dz / n / POS_SCALE, -0.35, 0.0)),
                   0, 0, 0, R.g(+1)]
            R.step([row] * n)
            o = R.observe()
            zs.append(round(float(o.pos[2]), 4))
            if o.pos[2] < PRESS_Z + 0.004:
                break
            if len(zs) >= 3 and zs[-1] < 0.03 and abs(zs[-1] - zs[-3]) < 0.0015:
                break  # stalled on the pressed button
        log("press z trace %s" % zs)
        R.hold(+1, 3)
        R.move_to([bx, by, HOVER_Z], +1, vmax=0.02, tol=0.01, label_="button-up")
        o = R.observe()
        self.log.image("front_final.png", o.front)


def main(ctx):
    task = None
    try:
        task = Task(ctx)
        task.run()
    except EpisodeEnded:
        if task:
            task.log("episode ended; stopping")
    except Exception as ex:
        try:
            task.log("FATAL %r\n%s" % (ex, traceback.format_exc()))
        except Exception:
            print("FATAL", ex, traceback.format_exc())
    finally:
        try:
            if task:
                st = task.robot.status()
                if st is not None:
                    task.log.dump("final_status.json", shrink(st.meta))
                task.log("exit: steps=%d" % task.robot.steps)
        except Exception:
            pass
